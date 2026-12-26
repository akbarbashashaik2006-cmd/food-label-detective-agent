"""
Label photo reader: barcode decoding + OCR text extraction.

Free tools, tried in order:
1. OpenCV barcode detector (offline)  -> reads EAN/UPC barcodes from a photo.
2. EasyOCR (offline, optional heavy install) -> reads label text.
3. OCR.space free cloud API (no install) -> reads label text when EasyOCR is absent.
   Set OCR_SPACE_API_KEY in .env for your own free key; the public demo key is used otherwise.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Optional, Union

try:
    from PIL import Image, ImageOps

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import easyocr

    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    import cv2
    import numpy as np

    CV2_BARCODE_AVAILABLE = hasattr(cv2, "barcode")
except ImportError:
    CV2_BARCODE_AVAILABLE = False

try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


OCR_SPACE_URL = "https://api.ocr.space/parse/image"
_OCR_SPACE_MAX_BYTES = 950_000  # free tier limit is 1 MB
_NOISE_RE = re.compile(
    r"(ingredients?|nutrition(al)?|facts|information|net\s*wt|weight|net\s*vol|"
    r"mfd|mfg|exp|batch|best before|per 100 ?g|energy|kcal)",
    re.IGNORECASE,
)


def _ocr_space_key() -> str:
    key = os.getenv("OCR_SPACE_API_KEY", "")
    if not key:
        env_file = Path(__file__).resolve().parent.parent / ".env"
        if env_file.is_file():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("OCR_SPACE_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key or "helloworld"  # OCR.space public demo key (rate-limited)


class OCRReader:
    """Image reader for food label inspection & product identification."""

    def __init__(self, languages: list[str] | None = None) -> None:
        self.languages = languages or ["en"]
        self._reader = None
        self.last_engine: str = ""

    # ── engines ───────────────────────────────

    @staticmethod
    def engine_status() -> dict[str, bool]:
        return {
            "barcode": CV2_BARCODE_AVAILABLE,
            "easyocr": EASYOCR_AVAILABLE,
            "cloud_ocr": REQUESTS_AVAILABLE,
        }

    def _get_reader(self):
        if EASYOCR_AVAILABLE and self._reader is None:
            self._reader = easyocr.Reader(self.languages, gpu=False)
        return self._reader

    @staticmethod
    def _to_pil(input_data) -> Optional["Image.Image"]:
        if not PIL_AVAILABLE:
            return None
        if isinstance(input_data, Image.Image):
            img = input_data
        elif isinstance(input_data, (bytes, bytearray)):
            img = Image.open(io.BytesIO(input_data))
        else:
            img = Image.open(str(input_data))
        img = ImageOps.exif_transpose(img)  # respect phone camera rotation
        return img.convert("RGB")

    # ── barcode ───────────────────────────────

    def decode_barcode(self, input_data) -> str:
        """Return the first EAN/UPC barcode found in the image, or ''."""
        if not CV2_BARCODE_AVAILABLE:
            return ""
        try:
            img = self._to_pil(input_data)
            if img is None:
                return ""
            img = img.copy()
            img.thumbnail((1600, 1600))  # phone photos are huge; detection works best ~1000-1600 px
            gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
            detector = cv2.barcode.BarcodeDetector()
            padded = cv2.copyMakeBorder(gray, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)

            def candidates():
                yield gray
                yield cv2.GaussianBlur(gray, (3, 3), 0)          # razor-sharp edges confuse the detector
                yield padded                                      # barcode touching the photo edge
                yield cv2.GaussianBlur(padded, (3, 3), 0)
                yield cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # tiny barcodes
                yield cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # huge barcodes

            for candidate in candidates():
                ok, infos, _types, _pts = detector.detectAndDecodeWithType(candidate)
                if ok:
                    for info in infos:
                        digits = "".join(ch for ch in str(info) if ch.isdigit())
                        if len(digits) in (8, 12, 13, 14):
                            return digits
        except Exception:  # noqa: BLE001 - barcode reading is best-effort
            return ""
        return ""

    # ── OCR ───────────────────────────────────

    def _ocr_easyocr(self, img: "Image.Image") -> list[str]:
        reader = self._get_reader()
        if not reader:
            return []
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        results = reader.readtext(buf.getvalue(), detail=0)
        return [str(r).strip() for r in results if str(r).strip()]

    def _ocr_space(self, img: "Image.Image") -> list[str]:
        if not REQUESTS_AVAILABLE:
            return []
        work = img.copy()
        work.thumbnail((1800, 1800))
        quality = 85
        while True:
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=quality)
            if buf.tell() <= _OCR_SPACE_MAX_BYTES or quality <= 35:
                break
            quality -= 10
        resp = requests.post(
            OCR_SPACE_URL,
            files={"file": ("label.jpg", buf.getvalue(), "image/jpeg")},
            data={"apikey": _ocr_space_key(), "language": "eng", "OCREngine": "2", "scale": "true"},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("IsErroredOnProcessing"):
            raise RuntimeError(str(payload.get("ErrorMessage") or "OCR.space error"))
        text = "\n".join(r.get("ParsedText", "") for r in payload.get("ParsedResults") or [])
        return [ln.strip() for ln in text.splitlines() if ln.strip()]

    def extract_text_and_product_name(
        self, input_data: Union[str, bytes, Path, "Image.Image"]
    ) -> tuple[str, str]:
        """
        Extract full text AND parse a candidate product name from an image.

        Returns (extracted_full_text, candidate_product_name).
        """
        lines: list[str] = []
        self.last_engine = ""
        try:
            img = self._to_pil(input_data)
        except Exception:  # noqa: BLE001
            img = None
        if img is None:
            return "", ""

        if EASYOCR_AVAILABLE:
            try:
                lines = self._ocr_easyocr(img)
                self.last_engine = "EasyOCR"
            except Exception:  # noqa: BLE001
                lines = []
        if not lines:
            try:
                lines = self._ocr_space(img)
                self.last_engine = "OCR.space"
            except Exception:  # noqa: BLE001
                lines = []

        if not lines:
            self.last_engine = ""
            return "", ""

        raw_text = " ".join(lines)
        return raw_text, self._guess_name(lines)

    @staticmethod
    def _guess_name(lines: list[str]) -> str:
        """Pick a plausible product name from the first few OCR lines."""
        for line in lines[:4]:
            cleaned = _NOISE_RE.sub("", line).strip(" :-,.")
            letters = sum(ch.isalpha() for ch in cleaned)
            if len(cleaned) > 2 and letters >= 3 and len(cleaned) <= 60:
                return cleaned
        return ""

    @staticmethod
    def extract_ingredients(text: str) -> str:
        """Return the part of OCR text after 'Ingredients:' when present."""
        match = re.search(r"ingredients?\s*[:\-]?\s*(.+)", text or "", re.IGNORECASE | re.DOTALL)
        if not match:
            return text or ""
        tail = match.group(1)
        stop = re.search(r"(nutrition|allergen|contains|best before|mfd|net\s*wt|storage)", tail, re.IGNORECASE)
        return (tail[: stop.start()] if stop else tail).strip(" .:")

    def extract_text(self, input_data: Union[str, bytes, Path, "Image.Image"]) -> str:
        text, _ = self.extract_text_and_product_name(input_data)
        return text
