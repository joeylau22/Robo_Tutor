"""Page-wise extraction for PDF and text files.

Native PDF text is not assumed to contain intact mathematics. OCR is a
fallback for sparse pages, not a reader of handwritten derivations.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE_BYTES = 150 * 1024 * 1024
SPARSE_CHARACTERS = 40


@dataclass
class PageText:
    page_number: int
    native_text: str = ""
    ocr_text: str = ""
    method: str = "native"
    warnings: list[str] = field(default_factory=list)
    failed: bool = False

    @property
    def preferred_text(self) -> str:
        if self.method == "ocr" and self.ocr_text.strip():
            return self.ocr_text
        if self.native_text.strip():
            return self.native_text
        return self.ocr_text


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _equation_warnings(text: str, image_count: int) -> list[str]:
    warnings = []
    stripped = text.strip()
    if "\ufffd" in text or "(cid:" in text:
        warnings.append("Native extraction contains missing glyphs. Equations may be corrupted.")
    if image_count and len(stripped) < SPARSE_CHARACTERS:
        warnings.append("The page has images and little native text. Equations may have been omitted.")
    elif image_count and len(re.findall(r"[A-Za-z]{4,}", stripped)) < 8:
        warnings.append("Native text looks incomplete relative to the page images.")
    return warnings


def _default_ocr(image, language: str) -> str:
    import pytesseract

    return pytesseract.image_to_string(image, lang=language) or ""


def _pixmap_image(pix):
    from PIL import Image
    import pymupdf

    if pix.n not in (3, 4):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    mode = "RGB" if pix.n == 3 else "RGBA"
    return Image.frombytes(mode, (pix.width, pix.height), pix.samples)


def extract_pdf(path: Path, enable_ocr: bool = True, ocr_language: str = "eng", ocr_runner=None, cache_dir: Path | None = None) -> list[PageText]:
    import pymupdf

    pages: list[PageText] = []
    try:
        document = pymupdf.open(path)
    except Exception as exc:
        return [PageText(page_number=1, method="failed", failed=True, warnings=[f"Could not open PDF: {exc}"])]
    try:
        for index, page in enumerate(document):
            page_number = index + 1
            try:
                native = page.get_text("text") or ""
                image_count = len(page.get_images())
                warnings = _equation_warnings(native, image_count)
                sparse = len(native.strip()) < SPARSE_CHARACTERS
                ocr_text = ""
                method = "native"
                if enable_ocr and sparse:
                    try:
                        ocr_text = _ocr_page(page, ocr_language, ocr_runner, cache_dir)
                        method = "ocr" if not native.strip() else "mixed"
                        warnings.append("OCR text is present. Tesseract is not a handwritten-mathematics reader.")
                    except Exception as exc:
                        warnings.append(f"OCR failed: {exc}")
                        method = "native"
                if not native.strip() and not ocr_text.strip():
                    warnings.append("No text was extracted from this page.")
                pages.append(
                    PageText(
                        page_number=page_number,
                        native_text=native,
                        ocr_text=ocr_text,
                        method=method,
                        warnings=warnings,
                    )
                )
            except Exception as exc:
                pages.append(
                    PageText(
                        page_number=page_number,
                        method="failed",
                        failed=True,
                        warnings=[f"Page failed and was skipped: {exc}"],
                    )
                )
    finally:
        document.close()
    return pages


def _ocr_page(page, language: str, ocr_runner, cache_dir: Path | None) -> str:
    import pymupdf

    pixmap = page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB)
    png = pixmap.tobytes("png")
    digest = hashlib.sha256(png).hexdigest()
    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{digest}.txt"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
    image = _pixmap_image(pixmap)
    runner = ocr_runner or _default_ocr
    text = runner(image, language) if ocr_runner is not None else runner(image, language)
    if cache_path is not None:
        cache_path.write_text(text or "", encoding="utf-8")
    return text or ""


def extract_text_file(path: Path) -> list[PageText]:
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"\n(?=# )", text) if text.startswith("#") or "\n# " in text else [text]
    pages = []
    for index, part in enumerate(parts, start=1):
        warnings = []
        if "\ufffd" in part:
            warnings.append("The file contained bytes that could not be decoded as UTF-8.")
        pages.append(PageText(page_number=index, native_text=part, method="markdown" if path.suffix.lower() in {".md", ".markdown"} else "text", warnings=warnings))
    return pages


def extract_document(path: Path, enable_ocr: bool = True, ocr_language: str = "eng", ocr_runner=None, cache_dir: Path | None = None) -> list[PageText]:
    if path.stat().st_size > MAX_FILE_BYTES:
        return [PageText(page_number=1, method="failed", failed=True, warnings=[f"File exceeds {MAX_FILE_BYTES} bytes and was skipped."])]
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path, enable_ocr=enable_ocr, ocr_language=ocr_language, ocr_runner=ocr_runner, cache_dir=cache_dir)
    if suffix in {".md", ".markdown", ".txt"}:
        return extract_text_file(path)
    return [PageText(page_number=1, method="failed", failed=True, warnings=[f"Unsupported file type {suffix}"])]
