"""Test script to verify OCR text reading works correctly.

Captures screen regions and attempts to read text from them. Also tests
preprocessing and number parsing with synthetic images.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from src.vision.screen_capture import ScreenCapture
from src.vision.ocr_reader import OCRReader


def test_preprocessing() -> None:
    """Test image preprocessing with a synthetic text image."""
    print("Testing preprocessing...")

    # Create a synthetic image with white text on a dark background
    img = np.zeros((60, 300, 3), dtype=np.uint8)
    img[:] = (40, 40, 40)  # dark background
    cv2.putText(img, "Level 1234", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    preprocessed = OCRReader._preprocess(img)
    print(f"  Input shape: {img.shape}, Output shape: {preprocessed.shape}")
    print(f"  Output is grayscale: {len(preprocessed.shape) == 2}")
    print("  Preprocessing OK")


def test_number_parsing() -> None:
    """Test the number parser handles common OCR artifacts."""
    print("\nTesting number parsing...")

    test_cases = [
        ("1234", 1234),
        ("Level 42", 42),
        ("HP: 1,500", 1500),
        ("lO23", 1023),   # 'l' -> '1', 'O' -> '0'
        ("", None),
        ("no digits here", None),
    ]

    for text, expected in test_cases:
        result = OCRReader._parse_number(text)
        status = "OK" if result == expected else "FAIL"
        print(f"  [{status}] _parse_number({text!r}) = {result} (expected {expected})")


def test_read_from_synthetic_image() -> None:
    """Test OCR reading from a synthetic image with known text."""
    print("\nTesting read_text_from_image with synthetic image...")

    # Create a clean image with clear text for OCR
    img = np.ones((80, 400, 3), dtype=np.uint8) * 255  # white background
    cv2.putText(img, "Hello World", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)

    reader = OCRReader()
    text = reader.read_text_from_image(img)
    print(f"  Detected text: {text!r}")

    # Test number reading from image
    num_img = np.ones((80, 300, 3), dtype=np.uint8) * 255
    cv2.putText(num_img, "2550", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)

    number = reader.read_number_from_image(num_img)
    print(f"  Detected number: {number}")


def test_read_from_screen() -> None:
    """Test reading text from an actual screen region."""
    print("\nTesting read_text from screen capture...")
    capture = ScreenCapture()
    reader = OCRReader(screen_capture=capture)

    # Capture a region near the top of the screen (often has UI text)
    text = reader.read_text(0, 0, 400, 50)
    print(f"  Text from top-left (0,0,400,50): {text!r}")

    # Test read_number from a screen region
    number = reader.read_number(0, 0, 400, 50)
    print(f"  Number from same region: {number}")

    capture.close()


def main() -> None:
    test_preprocessing()
    test_number_parsing()
    test_read_from_synthetic_image()
    test_read_from_screen()
    print("\nDone!")


if __name__ == "__main__":
    main()
