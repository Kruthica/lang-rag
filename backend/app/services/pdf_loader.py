"""
Load PDF, DOCX, plain-text, and image files into LangChain Document objects.

Supports selectable-text PDFs (fast path via pypdf), scanned/image PDFs via lazy
RapidOCR extraction, Word .docx documents, plain-text formats (.txt/.md/.csv),
and uploaded images (.png/.jpg/.jpeg/.webp).
"""

import hashlib
import io
import time
from pathlib import Path
from typing import Callable, Dict, List

from langchain_core.documents import Document
from pypdf import PdfReader

from app.core.logging_config import get_logger
from app.services.ocr_service import (
    OCRError,
    extract_text_from_image_bytes,
    release_ocr_scratch,
)
from app.utils.text_cleaner import clean_text

logger = get_logger(__name__)

MIN_TEXT_LEN_BEFORE_OCR = 25
MAX_OCR_SECONDS = 55.0
MAX_OCR_IMAGES_PER_PAGE = 6
TEXT_PAGE_CHAR_TARGET = 2500

PDF_EXTENSIONS = {".pdf"}
DOCX_EXTENSIONS = {".docx"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_EXTENSIONS = (
    PDF_EXTENSIONS | DOCX_EXTENSIONS | TEXT_EXTENSIONS | IMAGE_EXTENSIONS
)


class PDFLoadError(Exception):
    """Raised when an uploaded document cannot be read or parsed."""


def _page_has_visual_content(page) -> bool:
    """Return True if a sparse PDF page has images or drawing streams worth OCR'ing."""
    try:
        if page.images:
            return True
    except Exception:
        pass

    resources = page.get("/Resources")
    if hasattr(resources, "get_object"):
        resources = resources.get_object()
    if isinstance(resources, dict) and "/XObject" in resources:
        return True

    contents = page.get_contents()
    if contents is not None:
        try:
            data = contents.get_data() if hasattr(contents, "get_data") else b""
            if len(data) > 40:
                return True
        except Exception:
            return True
    return False


def _render_pdf_page_png(path: Path, zero_based_index: int) -> bytes | None:
    """Render a PDF page to PNG bytes via pypdfium2 when pypdf finds no embedded images."""
    try:
        import pypdfium2 as pdfium
    except Exception:
        return None

    pdf_doc = None
    page = None
    bitmap = None
    try:
        pdf_doc = pdfium.PdfDocument(str(path))
        page = pdf_doc[zero_based_index]
        bitmap = page.render(scale=1.5)
        pil_image = bitmap.to_pil()
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue()
    except Exception as exc:
        logger.debug(
            "pypdfium2 render failed for %s page %d: %s",
            path,
            zero_based_index + 1,
            exc,
        )
        return None
    finally:
        if bitmap is not None and hasattr(bitmap, "close"):
            bitmap.close()
        if page is not None and hasattr(page, "close"):
            page.close()
        if pdf_doc is not None and hasattr(pdf_doc, "close"):
            pdf_doc.close()


def _extract_pdf_page_ocr(
    path: Path,
    page,
    zero_based_index: int,
    image_ocr_cache: Dict[str, str],
) -> str:
    """Run OCR on embedded page images or rendered page fallback."""
    fragments: List[str] = []
    try:
        page_images = list(page.images)
    except Exception:
        page_images = []

    for img in page_images[:MAX_OCR_IMAGES_PER_PAGE]:
        raw = getattr(img, "data", b"") or b""
        if not raw:
            continue
        digest = hashlib.blake2b(raw, digest_size=8).hexdigest()
        if digest not in image_ocr_cache:
            image_ocr_cache[digest] = extract_text_from_image_bytes(raw)
        cached_text = image_ocr_cache[digest]
        if cached_text:
            fragments.append(cached_text)

    if not fragments and not page_images:
        rendered = _render_pdf_page_png(path, zero_based_index)
        if rendered:
            text = extract_text_from_image_bytes(rendered)
            if text:
                fragments.append(text)

    return clean_text("\n\n".join(fragments)) if fragments else ""


def _attach_document_metadata(
    pages: List[Document],
    document_id: str,
    filename: str,
    path: Path,
) -> List[Document]:
    documents: List[Document] = []
    for doc in pages:
        documents.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    "source": filename,
                    "document_id": document_id,
                    "page": doc.metadata.get("page", 1),
                    "file_path": str(path),
                },
            )
        )
    logger.info("Loaded %d pages/sections from %s", len(documents), filename)
    return documents


def _load_pdf_pages(
    path: Path,
    document_id: str,
    filename: str,
    enable_ocr: bool = True,
) -> List[Document]:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise PDFLoadError("Password-protected PDFs are not supported")
        if not reader.pages:
            raise PDFLoadError("PDF contains no pages")
    except PDFLoadError:
        raise
    except Exception as exc:
        logger.exception("Failed to load PDF %s", path)
        raise PDFLoadError(
            "Could not read this PDF. It may be corrupted or use unsupported encryption."
        ) from exc

    pages: List[Document] = []
    image_ocr_cache: Dict[str, str] = {}
    ocr_used = False
    ocr_failed = False
    ocr_deadline = time.monotonic() + MAX_OCR_SECONDS

    try:
        for page_index, page in enumerate(reader.pages):
            page_number = page_index + 1
            try:
                page_text = page.extract_text() or ""
            except Exception as exc:
                logger.debug(
                    "pypdf text extraction error on %s p%d: %s",
                    filename,
                    page_number,
                    exc,
                )
                page_text = ""

            cleaned = clean_text(page_text)
            if (
                enable_ocr
                and len(cleaned) < MIN_TEXT_LEN_BEFORE_OCR
                and _page_has_visual_content(page)
                and time.monotonic() < ocr_deadline
            ):
                try:
                    ocr_used = True
                    ocr_text = _extract_pdf_page_ocr(
                        path,
                        page,
                        page_index,
                        image_ocr_cache,
                    )
                    if ocr_text:
                        cleaned = (
                            f"{cleaned}\n\n{ocr_text}".strip()
                            if cleaned
                            else ocr_text
                        )
                except OCRError as exc:
                    ocr_failed = True
                    logger.warning("OCR skipped for %s p%d: %s", filename, page_number, exc)
                    break

            if cleaned:
                pages.append(
                    Document(
                        page_content=cleaned,
                        metadata={"source": filename, "page": page_number},
                    )
                )
    except PDFLoadError:
        raise
    except Exception as exc:
        logger.exception("Failed while extracting PDF pages for %s", path)
        raise PDFLoadError(
            "Could not read this PDF. It may be corrupted or use unsupported encryption."
        ) from exc
    finally:
        if ocr_used:
            release_ocr_scratch()

    if not pages:
        if ocr_failed:
            raise PDFLoadError(
                "PDF contains no extractable text and OCR could not process scanned pages."
            )
        raise PDFLoadError("PDF contains no extractable text")

    return _attach_document_metadata(pages, document_id, filename, path)


def _split_text_into_sections(text: str, filename: str) -> List[Document]:
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sections: List[Document] = []
    buffer: List[str] = []
    buffer_len = 0
    page_num = 1

    for para in paragraphs:
        if buffer and buffer_len + len(para) > TEXT_PAGE_CHAR_TARGET:
            sections.append(
                Document(
                    page_content="\n\n".join(buffer),
                    metadata={"source": filename, "page": page_num},
                )
            )
            page_num += 1
            buffer = [para]
            buffer_len = len(para)
        else:
            buffer.append(para)
            buffer_len += len(para) + 2

    if buffer:
        sections.append(
            Document(
                page_content="\n\n".join(buffer),
                metadata={"source": filename, "page": page_num},
            )
        )
    return sections


def _load_docx_pages(
    path: Path,
    document_id: str,
    filename: str,
    enable_ocr: bool = True,
) -> List[Document]:
    try:
        from docx import Document as DocxReader

        doc = DocxReader(str(path))
        blocks: List[str] = []
        for para in doc.paragraphs:
            txt = para.text.strip()
            if txt:
                blocks.append(txt)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    blocks.append(row_text)
    except Exception as exc:
        logger.exception("Failed to load DOCX %s", path)
        raise PDFLoadError("Could not read this DOCX file. It may be corrupted.") from exc

    cleaned = clean_text("\n\n".join(blocks))
    sections = _split_text_into_sections(cleaned, filename)
    if not sections:
        raise PDFLoadError("Document contains no extractable text")
    return _attach_document_metadata(sections, document_id, filename, path)


def _load_text_pages(
    path: Path,
    document_id: str,
    filename: str,
    enable_ocr: bool = True,
) -> List[Document]:
    raw_bytes = path.read_bytes()
    decoded = None
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    cleaned = clean_text(decoded or "")
    sections = _split_text_into_sections(cleaned, filename)
    if not sections:
        raise PDFLoadError("Document contains no extractable text")
    return _attach_document_metadata(sections, document_id, filename, path)


def _load_image_pages(
    path: Path,
    document_id: str,
    filename: str,
    enable_ocr: bool = True,
) -> List[Document]:
    if not enable_ocr:
        raise PDFLoadError("Image OCR is disabled")

    try:
        text = extract_text_from_image_bytes(path.read_bytes(), max_dim=1600)
    except OCRError as exc:
        raise PDFLoadError("Could not run OCR on this image") from exc
    finally:
        release_ocr_scratch()

    if not text:
        raise PDFLoadError("Image contains no readable text")
    return _attach_document_metadata(
        [Document(page_content=text, metadata={"source": filename, "page": 1})],
        document_id,
        filename,
        path,
    )


DOCUMENT_LOADERS: Dict[str, Callable[..., List[Document]]] = {
    **{ext: _load_pdf_pages for ext in PDF_EXTENSIONS},
    **{ext: _load_docx_pages for ext in DOCX_EXTENSIONS},
    **{ext: _load_text_pages for ext in TEXT_EXTENSIONS},
    **{ext: _load_image_pages for ext in IMAGE_EXTENSIONS},
}


def load_pdf(
    path: Path,
    document_id: str,
    filename: str,
    enable_ocr: bool = True,
) -> List[Document]:
    """
    Extract text per page from a PDF (with scanned-page OCR fallback) and attach metadata.
    """
    if not path.exists():
        raise PDFLoadError("Uploaded PDF could not be found during processing")
    if path.suffix.lower() != ".pdf":
        raise PDFLoadError("Only PDF files are supported")
    return _load_pdf_pages(path, document_id=document_id, filename=filename, enable_ocr=enable_ocr)


def load_document(
    path: Path,
    document_id: str,
    filename: str,
    enable_ocr: bool = True,
) -> List[Document]:
    """
    Extract text from any supported document format (.pdf, .docx, .txt, .md, .csv, .png, .jpg, .webp).
    """
    if not path.exists():
        raise PDFLoadError("Uploaded file could not be found during processing")

    loader = DOCUMENT_LOADERS.get(path.suffix.lower())
    if loader is None:
        raise PDFLoadError(
            "Unsupported file type. Upload PDF, DOCX, TXT, MD, CSV, PNG, or JPG files."
        )
    return loader(path, document_id=document_id, filename=filename, enable_ocr=enable_ocr)
