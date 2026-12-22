"""Flight video (MP4 or GIF) rendered from the 3-D viewer.

:func:`render_video` opens a ``viewer.html`` written by
:func:`~uavwindsim.pipeline.run_scenario` in a headless Chromium (Playwright),
asks the page for one frame per video time step
(``window.uavwindsim.frame(t, options)``) and pipes the frames to FFmpeg.
Frames are rendered deterministically, so the video does not depend on the
speed of the machine. Each frame shows the 3-D scene from the chosen camera
with an overlay: flight data, legend of the velocity triangle (ground
velocity = air velocity + wind), a mini-map with north and the wind arrow, a
progress bar and the data attribution (required for the city maps).

Needs the optional dependencies ``pip install "uavwindsim[video]"``
(Playwright and imageio-ffmpeg) and a Chromium for Playwright
(``python -m playwright install chromium``); an installed Chrome or Edge, or
any Chromium given with ``browser=``, also works.

The viewer itself can record a video in the browser ("Record video" button),
without Python, in real time.
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

CAMERAS = ("chase", "follow", "top", "overview")


def find_ffmpeg() -> str:
    """Path of an FFmpeg executable (imageio-ffmpeg's, else the one on PATH)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - depends on the installation
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError('FFmpeg not found: pip install "uavwindsim[video]" or install ffmpeg')


def _ffmpeg_command(ffmpeg: str, output: Path, fps: float, crf: int, gif_width: int) -> list[str]:
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", f"{fps:g}",
           "-c:v", "mjpeg", "-i", "-"]
    if output.suffix.lower() == ".gif":
        vf = (f"scale={gif_width}:-2:flags=lanczos,split[a][b];"
              "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
        return cmd + ["-vf", vf, "-loop", "0", str(output)]
    if output.suffix.lower() == ".webm":
        return cmd + ["-c:v", "libvpx-vp9", "-crf", str(crf + 10), "-b:v", "0", str(output)]
    return cmd + ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                  "-movflags", "+faststart", str(output)]


def _launch(playwright, browser: str | None, gpu: bool):
    args = [] if gpu else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    args += ["--ignore-gpu-blocklist"]
    browser = browser or os.environ.get("UAVWINDSIM_BROWSER")
    if browser:
        return playwright.chromium.launch(executable_path=browser, args=args)
    errors = []
    for kwargs in ({}, {"channel": "chrome"}, {"channel": "msedge"}):
        try:
            return playwright.chromium.launch(args=args, **kwargs)
        except Exception as exc:  # try the next browser
            errors.append(str(exc).splitlines()[0])
    raise RuntimeError("no Chromium found for Playwright: run `python -m playwright install "
                       "chromium` or pass browser=<path to chrome>.\n" + "\n".join(errors))


def render_video(viewer_html: str | Path, output: str | Path, *, fps: float = 30.0,
                 speed: float = 5.0, camera: str = "chase", width: int = 1280, height: int = 720,
                 start_s: float = 0.0, end_s: float | None = None, hold_s: float = 1.5,
                 exag: float = 1.0, uav_scale: float = 8.0, crf: int = 20, gif_fps: float = 12.0,
                 gif_width: int = 640, browser: str | None = None, gpu: bool = False,
                 verbose: bool = True) -> Path:
    """Render the flight in ``viewer_html`` to ``output`` (``.mp4``, ``.gif`` or ``.webm``).

    Parameters
    ----------
    fps, speed:
        Video frame rate and playback speed (flight seconds per video second).
        A GIF uses ``gif_fps`` frames per second and ``gif_width`` pixels.
    camera:
        ``"chase"`` (behind and above the UAV, along its smoothed course),
        ``"follow"`` (fixed offset), ``"top"`` or ``"overview"``.
    start_s, end_s, hold_s:
        Flight time span and how long the last frame is held [s].
    exag, uav_scale:
        Magnification of the tracking error (1 = true positions) and of the UAV
        model (drawn ``uav_scale`` times its size so that it stays visible).
    browser, gpu:
        Chromium executable (default: Playwright's, else Chrome or Edge) and
        whether to use the GPU (default: software WebGL, works headless).
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise ImportError('video export needs Playwright: pip install "uavwindsim[video]" '
                          "and python -m playwright install chromium") from exc
    if camera not in CAMERAS:
        raise ValueError(f"camera must be one of {CAMERAS}")
    viewer_html, output = Path(viewer_html).resolve(), Path(output)
    if not viewer_html.is_file():
        raise FileNotFoundError(viewer_html)
    gif = output.suffix.lower() == ".gif"
    if gif:
        fps = min(fps, gif_fps)
    width, height = 2 * (int(width) // 2), 2 * (int(height) // 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    log = print if verbose else (lambda *a, **k: None)
    options = {"width": width, "height": height, "camera": camera, "exag": exag,
               "uavScale": uav_scale, "exportOnly": True, "quality": 0.93}
    t0 = time.perf_counter()
    with sync_playwright() as pw:
        browser_ = _launch(pw, browser, gpu)
        try:
            page = browser_.new_page(viewport={"width": 960, "height": 600})
            page.goto(viewer_html.as_uri())
            page.wait_for_function("() => window.uavwindsim && window.uavwindsim.ready",
                                   timeout=180_000)
            duration = float(page.evaluate("() => window.uavwindsim.duration"))
            end = duration if end_s is None else min(float(end_s), duration)
            start = max(0.0, float(start_s))
            if end <= start:
                raise ValueError("end_s must be after start_s")
            step = speed / fps
            times = np.arange(start, end, step)
            times = np.r_[times, np.full(max(1, int(round(hold_s * fps))), end)]
            proc = subprocess.Popen(_ffmpeg_command(ffmpeg, output, fps, crf, gif_width),
                                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            last, shown = b"", -1
            try:
                for n, t in enumerate(times):
                    if n == 0 or t != times[n - 1]:
                        url = page.evaluate("([t, o]) => window.uavwindsim.frame(t, o)", [float(t), options])
                        last = base64.b64decode(url.split(",", 1)[1])
                    proc.stdin.write(last)
                    pct = int(100 * (n + 1) / len(times))
                    if pct // 10 != shown // 10:
                        shown = pct
                        log(f"  frame {n + 1}/{len(times)} ({pct} %, {time.perf_counter() - t0:.0f} s)",
                            flush=True)
            finally:
                proc.stdin.close()
                err = proc.stderr.read().decode(errors="replace")
                code = proc.wait()
            if code != 0:
                raise RuntimeError(f"FFmpeg failed ({code}): {err.strip()}")
        finally:
            browser_.close()
    log(f"wrote {output} ({len(times)} frames, {len(times) / fps:.1f} s of video, "
        f"{time.perf_counter() - t0:.0f} s)")
    return output
