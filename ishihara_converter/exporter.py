"""
Module: exporter
Description: Parallel multiprocessing frame renderer and FFmpeg raw-pipe video exporter.
Created: 2026-12-10
by: Bastian Proboste :D

Changelog:
- 2026-12-10 [v1.0.0]: Initial implementation.
- 2026-12-10 [v2.0.0]: Add ProcessPoolExecutor parallel frame rendering and Showcase Mode.
- 2026-12-10 [v2.1.0]: Forward showcase display and PiP simulation modes to ShowcaseCompositor.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import IO, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from ishihara_converter.models import (
    BackgroundMode,
    ExportConfig,
    ExportError,
    ExportProgress,
    OutputFormat,
    RenderConfig,
    ValidationError,
    VideoMetadata,
    VisionSimulationMode,
)
from ishihara_converter.renderer import IshiharaRenderer
from ishihara_converter.showcase import SHOWCASE_HEIGHT, SHOWCASE_WIDTH, ShowcaseCompositor
from ishihara_converter.video_io import probe_video


class VideoWriterProcess(Protocol):
    """Minimal subprocess protocol for streaming raw frames to FFmpeg."""

    stdin: IO[bytes] | None
    stderr: IO[bytes] | None
    returncode: int | None

    def wait(self, timeout: float | None = None) -> int:
        """Wait for process completion and return its exit code."""

    def poll(self) -> int | None:
        """Return process exit code if terminated, or None if still running."""

    def terminate(self) -> None:
        """Terminate the subprocess."""

    def kill(self) -> None:
        """Forcefully kill the subprocess."""


PopenFactory = Callable[..., VideoWriterProcess]
ProgressCallback = Callable[[ExportProgress], None]

_WORKER_RENDERER: IshiharaRenderer | None = None
_WORKER_SHOWCASE: ShowcaseCompositor | None = None
_WORKER_USE_BGRA: bool = False


def _init_export_worker(
    render_cfg: RenderConfig,
    use_bgra: bool,
    showcase_mode: bool,
    fps: float,
    total_frames: int,
    showcase_display_mode: VisionSimulationMode | None,
    showcase_pip_mode: VisionSimulationMode | None,
) -> None:
    """Initialize per-process Ishihara renderer and optional Showcase compositor."""
    global _WORKER_RENDERER, _WORKER_SHOWCASE, _WORKER_USE_BGRA
    _WORKER_RENDERER = IshiharaRenderer(render_cfg)
    _WORKER_USE_BGRA = use_bgra and (not showcase_mode)
    _WORKER_SHOWCASE = (
        ShowcaseCompositor(
            _WORKER_RENDERER,
            fps=fps,
            total_frames=total_frames,
            display_mode=showcase_display_mode,
            pip_mode=showcase_pip_mode,
        )
        if showcase_mode
        else None
    )


def _render_export_task(task: tuple[int, NDArray[np.uint8]]) -> bytes:
    """Render a single indexed BGR frame into raw BGR/BGRA bytes in a worker process."""
    frame_index, source_bgr = task
    if _WORKER_RENDERER is None:
        raise RuntimeError("Export worker renderer is not initialized")
    if _WORKER_SHOWCASE is not None:
        return _WORKER_SHOWCASE.compose_frame(source_bgr, frame_index).tobytes()
    return _WORKER_RENDERER.render_frame(
        source_bgr,
        return_bgra=_WORKER_USE_BGRA,
        frame_index=frame_index,
    ).tobytes()


def _default_popen_factory(
    command: list[str],
    *,
    creationflags: int,
) -> VideoWriterProcess:
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )


def _verify_ffmpeg_available(ffmpeg_path: str) -> str:
    """Confirm the configured FFmpeg binary exists and return an executable path."""
    candidate = Path(ffmpeg_path)
    if candidate.is_file():
        return str(candidate.resolve())
    resolved = shutil.which(ffmpeg_path)
    if resolved is None:
        raise ExportError(
            f"FFmpeg executable not found: {ffmpeg_path!r}. "
            "Set ISHIHARA_FFMPEG_PATH or add ffmpeg to PATH."
        )
    return resolved


def build_ffmpeg_command(
    config: ExportConfig,
    metadata: VideoMetadata,
    ffmpeg_path: str,
    use_bgra: bool,
) -> list[str]:
    """Construct the deterministic FFmpeg argument vector without shell interpolation."""
    if config.showcase_mode:
        width, height = SHOWCASE_WIDTH, SHOWCASE_HEIGHT
        effective_bgra = False
    else:
        width = config.render.output_size
        height = config.render.output_size
        effective_bgra = use_bgra

    pix_fmt_in = "bgra" if effective_bgra else "bgr24"
    cmd: list[str] = [
        ffmpeg_path,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        pix_fmt_in,
        "-s",
        f"{width}x{height}",
        "-r",
        f"{metadata.fps:.6f}",
        "-i",
        "-",
    ]

    mux_audio = config.keep_audio and config.output_format != OutputFormat.GIF
    if mux_audio:
        cmd.extend(
            [
                "-ss",
                f"{config.start_time:.3f}",
                "-to",
                f"{config.end_time:.3f}",
                "-i",
                str(config.input_path),
            ]
        )

    if config.output_format == OutputFormat.MP4:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "medium",
                "-movflags",
                "+faststart",
            ]
        )
        if mux_audio:
            cmd.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                ]
            )
    elif config.output_format == OutputFormat.WEBM:
        cmd.extend(
            [
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p" if effective_bgra else "yuv420p",
                "-crf",
                "24",
                "-b:v",
                "0",
                "-deadline",
                "good",
                "-cpu-used",
                "2",
            ]
        )
        if effective_bgra:
            cmd.extend(["-auto-alt-ref", "0"])
        if mux_audio:
            cmd.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "128k",
                    "-shortest",
                ]
            )
    elif config.output_format == OutputFormat.GIF:
        reserve = ":reserve_transparent=1" if effective_bgra else ""
        filter_graph = (
            "split[s0][s1];"
            f"[s0]palettegen=max_colors=256:stats_mode=diff{reserve}[p];"
            "[s1][p]paletteuse=dither=floyd_steinberg"
        )
        cmd.extend(["-filter_complex", filter_graph])
    else:
        raise ValidationError(f"Unsupported output format: {config.output_format}")

    cmd.append(str(config.output_path))
    return cmd


def _drain_stderr(
    stream: IO[bytes] | None,
    tail: deque[str],
) -> None:
    """Continuously drain process stderr into a bounded deque to avoid pipe deadlocks."""
    if stream is None:
        return
    try:
        for raw_line in iter(stream.readline, b""):
            decoded = raw_line.decode("utf-8", errors="replace").rstrip()
            if decoded:
                tail.append(decoded)
    finally:
        stream.close()


def _cleanup_partial_file(path: Path) -> None:
    """Best-effort removal of incomplete output files after failure or cancellation."""
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _write_frame_bytes(
    stdin: IO[bytes],
    payload: bytes,
    stderr_tail: deque[str],
) -> None:
    try:
        stdin.write(payload)
    except BrokenPipeError as exc:
        raise ExportError(
            "FFmpeg terminated unexpectedly while receiving frames: "
            + " | ".join(stderr_tail)
        ) from exc


def export_video(
    config: ExportConfig,
    *,
    ffmpeg_path: str = "ffmpeg",
    logger: logging.Logger | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    popen_factory: PopenFactory | None = None,
) -> Path:
    """Render trimmed video frames (parallelized across CPU cores) and encode via FFmpeg."""
    active_logger = logger or logging.getLogger("ishihara_converter")
    resolved_ffmpeg = _verify_ffmpeg_available(ffmpeg_path)
    metadata = probe_video(config.input_path)

    if config.start_time >= metadata.duration_sec:
        raise ValidationError(
            f"start_time ({config.start_time:.2f}s) must be less than video duration "
            f"({metadata.duration_sec:.2f}s)"
        )
    clamped_end = min(config.end_time, metadata.duration_sec)
    if clamped_end <= config.start_time:
        raise ValidationError("Trim window contains no frames")

    effective_config = ExportConfig(
        input_path=metadata.path,
        output_path=config.output_path.expanduser().resolve(),
        output_format=config.output_format,
        start_time=config.start_time,
        end_time=clamped_end,
        keep_audio=config.keep_audio,
        render=config.render,
        showcase_mode=config.showcase_mode,
        workers=config.workers,
        showcase_display_mode=config.showcase_display_mode,
        showcase_pip_mode=config.showcase_pip_mode,
    )

    supports_alpha = effective_config.output_format in (
        OutputFormat.WEBM,
        OutputFormat.GIF,
    )
    use_bgra = (
        not effective_config.showcase_mode
        and effective_config.render.background == BackgroundMode.TRANSPARENT
        and supports_alpha
    )
    effective_render = effective_config.render
    if (
        not effective_config.showcase_mode
        and effective_config.render.background == BackgroundMode.TRANSPARENT
        and not supports_alpha
    ):
        active_logger.warning(
            "MP4 does not support alpha transparency; falling back to black background"
        )
        effective_render = RenderConfig(
            deficiency=effective_config.render.deficiency,
            min_radius=effective_config.render.min_radius,
            max_radius=effective_config.render.max_radius,
            density=effective_config.render.density,
            background=BackgroundMode.BLACK,
            output_size=effective_config.render.output_size,
            threshold=effective_config.render.threshold,
            invert_mask=effective_config.render.invert_mask,
            seed=effective_config.render.seed,
            palette_preset=effective_config.render.palette_preset,
            inverse_mode=effective_config.render.inverse_mode,
            jitter_strength=effective_config.render.jitter_strength,
            dithering=effective_config.render.dithering,
        )

    effective_config.output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_ffmpeg_command(
        effective_config,
        metadata,
        resolved_ffmpeg,
        use_bgra=use_bgra,
    )

    start_frame = max(0, int(round(effective_config.start_time * metadata.fps)))
    end_frame = min(
        metadata.frame_count,
        max(start_frame + 1, int(round(effective_config.end_time * metadata.fps))),
    )
    total_frames = max(1, end_frame - start_frame)
    worker_count = (
        effective_config.workers
        if effective_config.workers > 0
        else max(1, min(os.cpu_count() or 1, 8))
    )

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    factory = popen_factory or _default_popen_factory

    active_logger.info(
        "Starting Ishihara video export",
        extra={
            "context": {
                "input": str(effective_config.input_path),
                "output": str(effective_config.output_path),
                "format": effective_config.output_format.value,
                "frames": total_frames,
                "workers": worker_count,
                "showcase_mode": effective_config.showcase_mode,
                "use_bgra": use_bgra,
            }
        },
    )

    cap = cv2.VideoCapture(str(effective_config.input_path))
    if not cap.isOpened():
        cap.release()
        raise ExportError(f"Unable to open video for export: {effective_config.input_path}")

    stderr_tail: deque[str] = deque(maxlen=100)
    proc = factory(cmd, creationflags=creationflags)
    stderr_thread = threading.Thread(
        target=_drain_stderr,
        args=(proc.stderr, stderr_tail),
        daemon=True,
    )
    stderr_thread.start()

    start_wall = time.monotonic()
    cancelled = False

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
        if proc.stdin is None:
            raise ExportError("FFmpeg stdin pipe is unavailable")

        rendered_count = 0
        use_pool = worker_count > 1 and total_frames >= 4

        if use_pool:
            chunk_size = worker_count * 4
            with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_init_export_worker,
                initargs=(
                    effective_render,
                    use_bgra,
                    effective_config.showcase_mode,
                    metadata.fps,
                    total_frames,
                    effective_config.showcase_display_mode,
                    effective_config.showcase_pip_mode,
                ),
            ) as executor:
                frame_idx = 0
                eof_reached = False
                while frame_idx < total_frames and not eof_reached:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break

                    chunk: list[tuple[int, NDArray[np.uint8]]] = []
                    for _ in range(chunk_size):
                        if frame_idx >= total_frames:
                            break
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            eof_reached = True
                            break
                        chunk.append((frame_idx, np.ascontiguousarray(frame[:, :, :3])))
                        frame_idx += 1

                    if not chunk:
                        break

                    for encoded_bytes in executor.map(_render_export_task, chunk):
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        _write_frame_bytes(proc.stdin, encoded_bytes, stderr_tail)
                        rendered_count += 1
                        if progress_callback is not None:
                            progress_callback(
                                ExportProgress(
                                    current_frame=rendered_count,
                                    total_frames=total_frames,
                                    stage="rendering",
                                    elapsed_sec=time.monotonic() - start_wall,
                                )
                            )
                    if cancelled:
                        break
        else:
            renderer = IshiharaRenderer(effective_render)
            showcase = (
                ShowcaseCompositor(
                    renderer,
                    fps=metadata.fps,
                    total_frames=total_frames,
                    display_mode=effective_config.showcase_display_mode,
                    pip_mode=effective_config.showcase_pip_mode,
                )
                if effective_config.showcase_mode
                else None
            )
            for frame_idx in range(total_frames):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                source_bgr = frame[:, :, :3]
                if showcase is not None:
                    out_bytes = showcase.compose_frame(source_bgr, frame_idx).tobytes()
                else:
                    out_bytes = renderer.render_frame(
                        source_bgr,
                        return_bgra=use_bgra,
                        frame_index=frame_idx,
                    ).tobytes()
                _write_frame_bytes(proc.stdin, out_bytes, stderr_tail)

                rendered_count += 1
                if progress_callback is not None:
                    progress_callback(
                        ExportProgress(
                            current_frame=rendered_count,
                            total_frames=total_frames,
                            stage="rendering",
                            elapsed_sec=time.monotonic() - start_wall,
                        )
                    )

        if cancelled:
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            stderr_thread.join(timeout=2.0)
            _cleanup_partial_file(effective_config.output_path)
            raise ExportError("Export cancelled by user")

        if progress_callback is not None:
            progress_callback(
                ExportProgress(
                    current_frame=rendered_count,
                    total_frames=total_frames,
                    stage="finalizing",
                    elapsed_sec=time.monotonic() - start_wall,
                )
            )

        proc.stdin.close()
        return_code = proc.wait()
        stderr_thread.join(timeout=3.0)

        if return_code != 0:
            _cleanup_partial_file(effective_config.output_path)
            detail = " | ".join(list(stderr_tail)[-8:])
            raise ExportError(
                f"FFmpeg exited with status {return_code}: {detail}"
            )

        active_logger.info(
            "Ishihara video export completed",
            extra={
                "context": {
                    "output": str(effective_config.output_path),
                    "rendered_frames": rendered_count,
                    "elapsed_sec": round(time.monotonic() - start_wall, 3),
                }
            },
        )
        return effective_config.output_path
    except Exception:
        if not cancelled:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                proc.terminate()
            _cleanup_partial_file(effective_config.output_path)
        raise
    finally:
        cap.release()
