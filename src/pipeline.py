"""
IRIS — Image Rendering Intelligent System
Main video processing pipeline.
"""

import argparse
import cv2
import numpy as np
from pathlib import Path

from motion_vectors import classify_motion_vectors
from inpainting import reconstruct_background
from detector import ObstructionDetector

MOTION_THRESHOLD = 2.5


def process_video(input_path: str, output_path: str, mode: str = "auto") -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    detector = ObstructionDetector() if mode == "auto" else None

    ret, prev_frame = cap.read()
    if not ret:
        raise ValueError("Could not read first frame")

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if mode == "auto":
            # Motion vector analysis to find obstruction mask
            mask = classify_motion_vectors(prev_gray, gray, MOTION_THRESHOLD)
            # Optionally refine with deep learning detector
            if detector:
                dl_mask = detector.predict(frame)
                mask = cv2.bitwise_or(mask, dl_mask)
        else:
            # Manual mode: mask passed via ROI selection (placeholder)
            mask = np.zeros((height, width), dtype=np.uint8)

        # Reconstruct background where obstruction is detected
        clean_frame = reconstruct_background(frame, mask)
        out.write(clean_frame)

        prev_gray = gray
        frame_count += 1

    cap.release()
    out.release()
    print(f"Processed {frame_count} frames → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IRIS Video Obstruction Remover")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output", required=True, help="Output video path")
    parser.add_argument("--mode", choices=["auto", "manual"], default="auto")
    args = parser.parse_args()
    process_video(args.input, args.output, args.mode)
