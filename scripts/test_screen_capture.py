"""Test script to verify screen capture works correctly."""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
from src.vision.screen_capture import ScreenCapture


def main() -> None:
    capture = ScreenCapture()

    # Test full screen capture
    print("Capturing full screen...")
    img = capture.capture_full()
    print(f"  Shape: {img.shape}, dtype: {img.dtype}")
    cv2.imwrite("test_full_capture.png", img)
    print("  Saved to test_full_capture.png")

    # Test region capture
    print("Capturing region (100, 100, 400, 300)...")
    region = capture.capture_region(100, 100, 400, 300)
    print(f"  Shape: {region.shape}, dtype: {region.dtype}")
    cv2.imwrite("test_region_capture.png", region)
    print("  Saved to test_region_capture.png")

    # Benchmark FPS
    print("Benchmarking capture FPS (100 frames)...")
    start = time.time()
    for _ in range(100):
        capture.capture_full()
    elapsed = time.time() - start
    fps = 100.0 / elapsed
    print(f"  {fps:.1f} FPS ({elapsed:.2f}s for 100 frames)")

    capture.close()
    print("Done!")


if __name__ == "__main__":
    main()
