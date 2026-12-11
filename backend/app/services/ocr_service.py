"""Lazy, memory-bounded OCR extraction for scanned PDFs and uploaded images."""

import gc
import io
import threading
from typing import Optional

from app.core.logging_config import get_logger
from app.utils.text_cleaner import clean_text

logger = get_logger(__name__)

_OCR_LOCK = threading.Lock()
_OCR_ENGINE = None

DEFAULT_MAX_IMAGE_DIM = 1200
MIN_IMAGE_WIDTH = 48
MIN_IMAGE_HEIGHT = 24
MIN_IMAGE_BYTES = 500


class OCRError(Exception):
    """Raised when image OCR cannot initialize or run."""


def _get_ocr_engine():
    """Initialize RapidOCR lazily with low thread count for 512MB hosts."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE

    with _OCR_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        try:
            from rapidocr import RapidOCR

            _OCR_ENGINE = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                }
            )
            logger.info("Initialized RapidOCR engine for scanned document extraction")
            return _OCR_ENGINE
        except Exception as exc:
            logger.warning("RapidOCR engine initialization failed: %s", exc)
            raise OCRError("OCR engine could not be initialized") from exc


def extract_text_from_image_bytes(
    image_bytes: bytes,
    max_dim: int = DEFAULT_MAX_IMAGE_DIM,
) -> str:
    """
    Extract cleaned text from raw PNG/JPEG/WebP/TIFF image bytes.

    Tiny UI badges/icons are skipped so repeated logos do not waste OCR budget.
    """
    if not image_bytes or len(image_bytes) < MIN_IMAGE_BYTES:
        return ""

    from PIL import Image

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            width, height = opened.size
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                return ""
            image = opened.convert("RGB")
    except Exception as exc:
        logger.debug("Skipping unreadable image bytes during OCR: %s", exc)
        return ""

    if max(image.size) > max_dim:
        scale = max_dim / max(image.size)
        resized_dims = (
            max(1, int(image.width * scale)),
            max(1, int(image.height * scale)),
        )
        image = image.resize(resized_dims, Image.Resampling.BILINEAR)

    try:
        engine = _get_ocr_engine()
        result = engine(image)
        if not result or not getattr(result, "txts", None):
            return ""
        raw_text = "\n".join(str(line) for line in result.txts if line)
        return clean_text(raw_text)
    except OCRError:
        raise
    except Exception as exc:
        logger.warning("OCR inference failed for image (%dx%d): %s", *image.size, exc)
        return ""
    finally:
        image.close()


def release_ocr_scratch() -> None:
    """Run garbage collection after a multi-page OCR batch."""
    gc.collect()
