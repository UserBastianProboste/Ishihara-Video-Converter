"""
Module: test_exporter
Description: Offline unit tests for FFmpeg command construction and parallel export pipeline.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add showcase_mode 1280x720 command and multiprocessing worker=2 tests.
"""

from __future__ import annotations

import io
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from ishihara_converter.exporter import build_ffmpeg_command, export_video
from ishihara_converter.models import (
    BackgroundMode,
    ExportConfig,
    ExportError,
    OutputFormat,
    RenderConfig,
    VideoMetadata,
)


class _FakePipeProcess:
    def __init__(self, returncode: int = 0, stderr_bytes: bytes = b"") -> None:
        self.stdin = io.BytesIO()
        self.stderr = io.BytesIO(stderr_bytes)
        self.returncode: int | None = None
        self._final_rc = returncode
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = self._final_rc
        return self._final_rc

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -1

    def kill(self) -> None:
        self.terminated = True
        self.returncode = -9


def _dummy_metadata(tmp_path: Path) -> VideoMetadata:
    return VideoMetadata(
        path=tmp_path / "input.mp4",
        width=320,
        height=240,
        fps=24.0,
        frame_count=24,
        duration_sec=1.0,
    )


def _create_tiny_avi(path: Path, frames: int = 8) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    for idx in range(frames):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.circle(frame, (40 + idx * 8, 60), 25, (230, 230, 230), -1)
        writer.write(frame)
    writer.release()
    return path


def test_build_ffmpeg_command_variants(tmp_path: Path) -> None:
    """Verify exact FFmpeg CLI argument vectors for MP4, WebM alpha, GIF, and Showcase."""
    meta = _dummy_metadata(tmp_path)
    render_cfg = RenderConfig(output_size=256, background=BackgroundMode.TRANSPARENT)

    mp4_cfg = ExportConfig(
        input_path=meta.path,
        output_path=tmp_path / "out.mp4",
        output_format=OutputFormat.MP4,
        start_time=0.1,
        end_time=0.9,
        keep_audio=True,
        render=render_cfg,
    )
    mp4_cmd = build_ffmpeg_command(mp4_cfg, meta, "ffmpeg", use_bgra=False)
    assert "libx264" in mp4_cmd
    assert "bgr24" in mp4_cmd
    assert "-ss" in mp4_cmd
    assert "aac" in mp4_cmd

    webm_cfg = ExportConfig(
        input_path=meta.path,
        output_path=tmp_path / "out.webm",
        output_format=OutputFormat.WEBM,
        start_time=0.0,
        end_time=1.0,
        keep_audio=False,
        render=render_cfg,
    )
    webm_cmd = build_ffmpeg_command(webm_cfg, meta, "ffmpeg", use_bgra=True)
    assert "libvpx-vp9" in webm_cmd
    assert "bgra" in webm_cmd
    assert "yuva420p" in webm_cmd
    assert "-auto-alt-ref" in webm_cmd
    assert "-ss" not in webm_cmd

    gif_cfg = ExportConfig(
        input_path=meta.path,
        output_path=tmp_path / "out.gif",
        output_format=OutputFormat.GIF,
        start_time=0.0,
        end_time=1.0,
        keep_audio=True,
        render=render_cfg,
    )
    gif_cmd = build_ffmpeg_command(gif_cfg, meta, "ffmpeg", use_bgra=True)
    assert "-filter_complex" in gif_cmd
    assert "reserve_transparent=1" in " ".join(gif_cmd)
    assert "aac" not in gif_cmd

    showcase_cfg = ExportConfig(
        input_path=meta.path,
        output_path=tmp_path / "showcase.mp4",
        output_format=OutputFormat.MP4,
        start_time=0.0,
        end_time=1.0,
        keep_audio=False,
        render=render_cfg,
        showcase_mode=True,
    )
    showcase_cmd = build_ffmpeg_command(showcase_cfg, meta, "ffmpeg", use_bgra=True)
    assert "1280x720" in showcase_cmd
    assert "bgr24" in showcase_cmd


@pytest.mark.parametrize("workers", [1, 2])
def test_export_video_streams_frames_with_mock_ffmpeg(
    tmp_path: Path,
    workers: int,
) -> None:
    """Verify sequential and multiprocessing frame streaming with mocked FFmpeg."""
    src_avi = _create_tiny_avi(tmp_path / "sample.avi", frames=6)
    fake_ffmpeg = tmp_path / "ffmpeg.exe"
    fake_ffmpeg.write_bytes(b"stub")

    fake_proc = _FakePipeProcess(returncode=0)
    captured_cmds: list[list[str]] = []

    def _factory(cmd: list[str], *, creationflags: int) -> _FakePipeProcess:
        _ = creationflags
        captured_cmds.append(cmd)
        return fake_proc

    out_path = tmp_path / f"out_w{workers}.mp4"
    cfg = ExportConfig(
        input_path=src_avi,
        output_path=out_path,
        output_format=OutputFormat.MP4,
        start_time=0.0,
        end_time=0.6,
        keep_audio=False,
        render=RenderConfig(output_size=160, min_radius=4, max_radius=8),
        workers=workers,
    )

    progress_events: list[int] = []
    result = export_video(
        cfg,
        ffmpeg_path=str(fake_ffmpeg),
        progress_callback=lambda p: progress_events.append(p.current_frame),
        popen_factory=_factory,
    )
    assert result == out_path.resolve()
    assert len(captured_cmds) == 1
    assert len(progress_events) >= 1


def test_export_video_cancellation_and_failure_cleanup(tmp_path: Path) -> None:
    """Ensure cancellation and non-zero FFmpeg exits raise ExportError and clean up."""
    src_avi = _create_tiny_avi(tmp_path / "sample.avi", frames=6)
    fake_ffmpeg = tmp_path / "ffmpeg.exe"
    fake_ffmpeg.write_bytes(b"stub")

    out_cancel = tmp_path / "cancelled.mp4"
    out_cancel.write_bytes(b"partial")
    cancel_evt = threading.Event()
    cancel_evt.set()

    cfg_cancel = ExportConfig(
        input_path=src_avi,
        output_path=out_cancel,
        output_format=OutputFormat.MP4,
        start_time=0.0,
        end_time=0.6,
        keep_audio=False,
        render=RenderConfig(output_size=160, min_radius=4, max_radius=8),
        workers=1,
    )
    with pytest.raises(ExportError):
        export_video(
            cfg_cancel,
            ffmpeg_path=str(fake_ffmpeg),
            cancel_event=cancel_evt,
            popen_factory=lambda _c, *, creationflags: _FakePipeProcess(0),
        )
    assert not out_cancel.exists()

    out_fail = tmp_path / "failed.mp4"
    out_fail.write_bytes(b"partial")
    cfg_fail = ExportConfig(
        input_path=src_avi,
        output_path=out_fail,
        output_format=OutputFormat.MP4,
        start_time=0.0,
        end_time=0.6,
        keep_audio=False,
        render=RenderConfig(output_size=160, min_radius=4, max_radius=8),
        workers=1,
    )
    with pytest.raises(ExportError, match="status 1"):
        export_video(
            cfg_fail,
            ffmpeg_path=str(fake_ffmpeg),
            popen_factory=lambda _c, *, creationflags: _FakePipeProcess(
                1, b"mock encoder error"
            ),
        )
    assert not out_fail.exists()
