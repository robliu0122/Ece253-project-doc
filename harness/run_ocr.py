"""OCR harness -- owner: Rob.

Frozen Tesseract configuration shared by every experiment so comparisons are fair.
Pin Tesseract to v5.3.x on every machine.
"""

TESSERACT_LANG = "eng"
TESSERACT_CONFIG = "--oem 1 --psm 3 --dpi 300"


def run_ocr(image) -> str:
    """Run OCR on a preprocessed image and return the raw transcription.

    image: grayscale float32 in [0, 1] (or uint8) page image.
    Returns the recognized text (case + punctuation preserved).
    """
    raise NotImplementedError("wire up pytesseract with TESSERACT_LANG / TESSERACT_CONFIG")
