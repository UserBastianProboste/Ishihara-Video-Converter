"""
Module: video_io
Description: Safe OpenCV video probing and single-frame seeking utilities.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from ishihara_converter.models import ValidationError, VideoMetadata

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".avi", ".mkv"}
)


def _validate_video_path(path: Path) -> Path:
    """Validate that path exists and uses a supported video file extension."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValidationError(f"Video file not found: {resolved}")
    if resolved.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValidationError(
            f"Unsupported video extension {resolved.suffix!r}; "
            f"expected one of {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
        )
    return resolved


def probe_video(path: Path) -> VideoMetadata:
    """Probe dimensions, FPS, frame count, and duration of a video file."""
    resolved = _validate_video_path(path)
    cap = cv2.VideoCapture(str(resolved))
    if not cap.isOpened():
        cap.release()
        raise ValidationError(f"Unable to open video file: {resolved}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = 30.0 if (math.isnan(raw_fps) or math.isinf(raw_fps) or raw_fps <= 0.0) else raw_fps
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValidationError(f"Video contains no decodable frames: {resolved}")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if frame_count <= 0:
            counted = 1
            while cap.grab():
                counted += 1
            frame_count = counted

        duration_sec = float(frame_count) / fps
        return VideoMetadata(
            path=resolved,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


def read_frame_at_time(path: Path, timestamp_sec: float) -> NDArray[np.uint8]:
    """Decode a single BGR frame nearest to timestamp_sec from a video file."""
    if timestamp_sec < 0.0:
        raise ValidationError(
            f"timestamp_sec must be non-negative, got {timestamp_sec}"
        )
    resolved = _validate_video_path(path)
    cap = cv2.VideoCapture(str(resolved))
    if not cap.isOpened():
        cap.release()
        raise ValidationError(f"Unable to open video file: {resolved}")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = 30.0 if (math.isnan(raw_fps) or math.isinf(raw_fps) or raw_fps <= 0.0) else raw_fps
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_idx = max(0, int(round(timestamp_sec * fps)))
        if frame_count > 0:
            target_idx = min(target_idx, frame_count - 1)

        for offset in (0, -1, -2, -5):
            candidate_idx = max(0, target_idx + offset)
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(candidate_idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                return np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8)

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        ok, fallback = cap.read()
        if ok and fallback is not None:
            return np.ascontiguousarray(fallback[:, :, :3], dtype=np.uint8)

        raise ValidationError(
            f"Failed to read frame at {timestamp_sec:.3f}s from {resolved}"
        )
    finally:
        cap.release()

