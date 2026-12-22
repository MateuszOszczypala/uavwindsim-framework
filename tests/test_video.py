"""Flight video: viewer frame API, labels and (if a browser is available) MP4/GIF export."""
import json

import pytest

from uavwindsim import Scenario, run_scenario
from uavwindsim.pipeline import _labels


def test_viewer_has_frame_api_and_recorder(tmp_path, canyon_scenario):
    run = run_scenario(canyon_scenario, tmp_path / "run", cache_dir=tmp_path / "cache", figure=False)
    html = (run.output_dir / "viewer.html").read_text(encoding="utf-8")
    assert "window.uavwindsim = {" in html and 'id="rec"' in html and "MediaRecorder" in html
    data = json.loads(html.split('id="sim-data">', 1)[1].split("</script>", 1)[0])
    assert data["meta"]["label"] == canyon_scenario.name and data["meta"]["attribution"] is None


def test_city_runs_carry_attribution():
    sc = Scenario(name="x", environment={"city": "warsaw"},
                  control_points=[[20, 20, 5], [30, 30, 5], [40, 40, 5], [50, 50, 5]])
    label, attribution = _labels(sc)
    assert label.startswith("Warsaw") and "OpenStreetMap" in attribution


def _browser_or_skip():
    pytest.importorskip("playwright.sync_api")
    pytest.importorskip("imageio_ffmpeg")
    from playwright.sync_api import sync_playwright
    from uavwindsim.video import _launch
    try:
        with sync_playwright() as pw:
            _launch(pw, None, False).close()
    except Exception as exc:  # no Chromium installed
        pytest.skip(f"no browser for Playwright: {exc}")


@pytest.mark.parametrize("suffix", [".mp4", ".gif"])
def test_render_video(tmp_path, canyon_scenario, suffix):
    _browser_or_skip()
    import imageio_ffmpeg
    from uavwindsim.video import render_video
    run = run_scenario(canyon_scenario, tmp_path / "run", cache_dir=tmp_path / "cache", figure=False)
    out = render_video(run.output_dir / "viewer.html", tmp_path / f"flight{suffix}", fps=10,
                       speed=5.0, end_s=4.0, hold_s=0.5, width=320, height=180, verbose=False)
    assert out.stat().st_size > 1000
    if suffix == ".mp4":
        frames, secs = imageio_ffmpeg.count_frames_and_secs(str(out))
        assert frames == 8 + 5 and secs == pytest.approx(1.3, abs=0.15)
