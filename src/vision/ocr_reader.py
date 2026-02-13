"""OCR text reading module using EasyOCR for extracting text from game UI."""

import re
from typing import Any, Optional

import cv2
import numpy as np

from src.vision.screen_capture import ScreenCapture


class OCRReader:
    """Reads on-screen text (levels, quest descriptions, stat values) using EasyOCR.

    Includes image preprocessing (grayscale, threshold, contrast) to improve
    accuracy on game text rendered over complex backgrounds.
    """

    def __init__(self, screen_capture: Optional[ScreenCapture] = None) -> None:
        """Initialize OCR reader.

        Args:
            screen_capture: ScreenCapture instance for taking screenshots.
                           If None, creates a new one.
        """
        self._screen = screen_capture or ScreenCapture()
        self._reader: Any = None  # Lazy-loaded EasyOCR Reader

    def _get_reader(self) -> Any:
        """Lazy-load the EasyOCR reader on first use.

        Returns:
            EasyOCR Reader instance.
        """
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        return self._reader

    @staticmethod
    def _preprocess(image: np.ndarray) -> np.ndarray:
        """Preprocess an image to improve OCR accuracy on game text.

        Applies grayscale conversion, contrast enhancement, and adaptive
        thresholding to make text stand out from game backgrounds.

        Args:
            image: Input image as BGR numpy array.

        Returns:
            Preprocessed grayscale image optimized for OCR.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Apply adaptive threshold to binarize text
        thresh = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        return thresh

    def read_text(self, x: int, y: int, w: int, h: int) -> str:
        """Capture a screen region and return recognized text.

        Args:
            x: Left edge of the region.
            y: Top edge of the region.
            w: Width of the region.
            h: Height of the region.

        Returns:
            Recognized text string (empty string if nothing detected).
        """
        image = self._screen.capture_region(x, y, w, h)
        return self.read_text_from_image(image)

    def read_number(self, x: int, y: int, w: int, h: int) -> Optional[int]:
        """Capture a screen region and return a parsed integer.

        Useful for reading level numbers, HP values, stat points, etc.

        Args:
            x: Left edge of the region.
            y: Top edge of the region.
            w: Width of the region.
            h: Height of the region.

        Returns:
            Parsed integer, or None if no number could be extracted.
        """
        text = self.read_text(x, y, w, h)
        return self._parse_number(text)

    def read_text_from_image(self, image: np.ndarray) -> str:
        """Read text from an already-captured image.

        Args:
            image: Image as BGR numpy array.

        Returns:
            Recognized text string (empty string if nothing detected).
        """
        preprocessed = self._preprocess(image)
        reader = self._get_reader()
        # EasyOCR readtext returns list of (bbox, text, confidence)
        results = reader.readtext(preprocessed, detail=1)  # type: ignore[union-attr]
        if not results:
            return ""
        # Join all detected text fragments in reading order (top to bottom, left to right)
        text_parts = [entry[1] for entry in results]
        return " ".join(text_parts).strip()

    def read_number_from_image(self, image: np.ndarray) -> Optional[int]:
        """Read a number from an already-captured image.

        Args:
            image: Image as BGR numpy array.

        Returns:
            Parsed integer, or None if no number could be extracted.
        """
        text = self.read_text_from_image(image)
        return self._parse_number(text)

    @staticmethod
    def _parse_number(text: str) -> Optional[int]:
        """Extract an integer from a text string.

        Handles common OCR artifacts like spaces in numbers, 'O' instead of '0',
        'l' instead of '1', etc.

        Args:
            text: Raw OCR text that should contain a number.

        Returns:
            Parsed integer, or None if no number found.
        """
        if not text:
            return None

        # Common OCR substitutions
        cleaned = text.replace("O", "0").replace("o", "0")
        cleaned = cleaned.replace("l", "1").replace("I", "1")
        cleaned = cleaned.replace(",", "").replace(" ", "")

        # Extract all digit sequences and return the first one
        numbers = re.findall(r"\d+", cleaned)
        if numbers:
            return int(numbers[0])
        return None
