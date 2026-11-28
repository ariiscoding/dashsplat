#!/usr/bin/env python3
"""Record the local viewer to an H.264 MP4; never uploads the result.

Uses the viewer's deterministic capture clock, a separate headless Chrome
session through Playwright CLI, and a small CPU ffmpeg encoder. Rendering a clip
does not validate its geometry. Explicitly failed scenes require --diagnostic.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit, quote
from urllib.request import urlopen
import uuid


CHECKOUT = Path(__file__).resolve().parents[1]


def capture_url(url, start, view):
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("capture requires an HTTP loopback URL on this computer")
    if parsed.username or parsed.password or parsed.path not in ("", "/"):
        raise ValueError("expected the viewer root URL without credentials")
    query = parse_qs(parsed.query)
    scene = query.get("scene", [""])[0]
    if not scene or scene in (".", "..") or any(c in scene for c in ("/", "\\", "\x00")):
        raise ValueError("URL must select one local scene by name")
    # Keep the scene and supported rendering choices, excluding external photo
    # and video URL overrides. A recording depicts geometry, not generated video.
    safe = {k: query[k][-1] for k in ("colour", "ground", "far") if k in query}
    safe.update(scene=scene, mode="stitched", t=str(start), paused="1", capture="1",
                dpr="1", bare="1", car="0", ribbon="0", envcap="0", photo="off",
                clouds="0")
    # An orbit uses the scene's declared inspection pivot when present. Explicit
    # chase/map choices still select those views; older scenes default to chase.
    if view in ("map", "chase"):
        safe["cam"] = view
    return urlunsplit((parsed.scheme, parsed.netloc, "/", urlencode(safe), "")), scene


def private_output(path):
    path = Path(path).expanduser().resolve()
    if path == CHECKOUT or CHECKOUT in path.parents:
        raise ValueError("capture output must be outside the source checkout")
    if path.suffix.lower() != ".mp4":
        raise ValueError("capture output must end in .mp4")
    if path.exists():
        raise FileExistsError("refusing to overwrite an existing recording")
    return path


def validate_settings(start, duration, fps, width, height):
    if not all(math.isfinite(v) for v in (start, duration, fps)):
        raise ValueError("times and frame rate must be finite")
    if start < 0 or not 0 < duration <= 30 or not 1 <= fps <= 30:
        raise ValueError("use nonnegative start, duration <=30 seconds and 1–30 fps")
    if min(width, height) < 240 or max(width, height) > 1920 or width * height > 1920 * 1080 or width % 2 or height % 2:
        raise ValueError("use even dimensions between 240 and 1920, at most 1080p pixels")


def scene_manifest(url, scene):
    parsed = urlsplit(url)
    base = urlunsplit((parsed.scheme, parsed.netloc, "/scenes/" + quote(scene, safe="") + "/", "", ""))
    with urlopen(base + "map.json", timeout=5) as response:
        manifest = json.load(response)
    with urlopen(base + "drive.json", timeout=5) as response:
        drive = json.load(response)
    return manifest, drive


INIT = r"""async page => {
  await page.waitForFunction(() => window.__capture && window.__rs?.drive &&
    (window.__rs?.tiles || window.__rs?.getStats().surface?.triangles || window.__rs?.getStats().surface?.error), undefined, {timeout:30000});
  await page.evaluate(() => {
    const app = window.__rs;
    window.__capture.hud(false);
    window.__capture.car(false);
    window.__capture.ribbon(false);
    app.setPlaying(false);
    const sp = app.spark;
    if (sp.driveSort && !sp.__recordWrapped) {
      const original = sp.driveSort.bind(sp);
      sp.driveSort = async function() {
        const before = sp.lastSortTime;
        await original();
        if (sp.lastSortTime !== before) sp.__recordSortedAt = sp.lastSortTime;
      };
      sp.__recordWrapped = true;
    }
    window.__recordFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
    window.__recordStep = async (time, dt, az, el, zoom) => {
      window.__capture.step(time, dt);
      if (app.ctl.mode !== 'map') app.ctl.setOrbit(az, el, zoom);
      await window.__recordFrame();
      await window.__recordFrame();
      const after = performance.now(), deadline = after + 15000;
      const renderedBefore = app.getStats().surface?.renderedFrames ?? 0;
      let stable = 0;
      while (performance.now() < deadline) {
        await window.__recordFrame();
        const s = window.__capture.state();
        if (s.surfaceError) throw new Error('Surface failed: ' + s.surfaceError);
        const stats = app.getStats();
        const sorted = !s.splats || !sp.__recordWrapped || sp.__recordSortedAt > after;
        const renderedSurface = stats.surface?.triangles > 0 && stats.surface?.renderedFrames > renderedBefore;
        const geometry = renderedSurface || stats.drawn > 0;
        // An opaque mesh does not start Spark's splat depth sort. Its own render
        // callback is the readiness evidence, even if Spark's sorter is wrapped.
        const ready = !(s.tiles || s.unfaded || s.atlas || s.movers || s.gen || s.env || s.surface) && s.kit && (renderedSurface || sorted) && geometry;
        stable = ready ? stable + 1 : 0;
        if (stable >= 3) return;
      }
      throw new Error('Viewer did not settle on visible geometry within 15 seconds');
    };
  });
  return {ready:true};
}"""


def record(url, out, start=0, duration=6, fps=15, width=960, height=540,
           view="orbit", orbit_start=-25, orbit_end=25, elevation=10, zoom=1,
           freeze_time=False, diagnostic=False):
    validate_settings(start, duration, fps, width, height)
    if view not in ("orbit", "chase", "map"):
        raise ValueError("view must be orbit, chase, or map")
    if not all(math.isfinite(x) for x in (orbit_start, orbit_end, elevation, zoom)) or not .42 <= zoom <= 2.8:
        raise ValueError("invalid orbit or zoom settings")
    out = private_output(out)
    url, scene = capture_url(url, start, view)
    manifest, drive = scene_manifest(url, scene)
    if not manifest.get("tiles") and not manifest.get("surface"):
        raise ValueError("scene has no geometry to record")
    status = manifest.get("quality", {}).get("status", "unvalidated")
    if status == "failed" and not diagnostic:
        raise ValueError("scene failed geometry checks; only --diagnostic recording is permitted")
    count = max(1, round(duration * fps))
    last = start if freeze_time else start + (count - 1) / fps
    if start < drive["t"][0] or last > drive["t"][-1]:
        raise ValueError("capture times lie outside the recorded camera path")
    programs = {name: shutil.which(name) for name in ("npx", "ffmpeg", "ffprobe")}
    if not all(programs.values()):
        raise RuntimeError("capture requires npx, ffmpeg and ffprobe in PATH")
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    session = "dashsplat-record-" + uuid.uuid4().hex[:10]
    cli = [programs["npx"], "--yes", "--package", "@playwright/cli", "playwright-cli", "-s=" + session]
    receipt = out.with_suffix(".capture.json")
    log_path = out.with_suffix(".capture.log")
    # Partial frames and partial MP4 are private and deleted on either completion
    # or error. A final MP4 appears only after ffprobe verifies the encoded stream.
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=out.parent) as temporary, log_path.open("w") as log:
        work = Path(temporary)
        (work / "frames").mkdir(mode=0o700)

        def command(args, timeout=60):
            result = subprocess.run(args, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, timeout=timeout)
            log.write(result.stdout)
            log.flush()
            # CLI reports some evaluation failures as structured output with exit
            # status zero. Never encode those partial frame sequences as success.
            if result.returncode or "### Error" in result.stdout:
                raise RuntimeError("capture command failed; inspect the private capture log")
            return result.stdout

        opened = False
        try:
            command(cli + ["open", "about:blank", "--browser", "chrome"])
            opened = True
            command(cli + ["resize", str(width), str(height)])
            navigate = """async page => {
              await page.context().route('**/*', route => {
                const u = new URL(route.request().url());
                const allowed = ['data:', 'blob:', 'about:'].includes(u.protocol) ||
                  (u.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(u.hostname));
                return allowed ? route.continue() : route.abort();
              });
              await page.goto(""" + json.dumps(url) + """, {waitUntil:'domcontentloaded'});
              return {localViewerLoaded:true};
            }"""
            command(cli + ["run-code", navigate])
            command(cli + ["run-code", INIT])
            if diagnostic:
                command(cli + ["run-code", """async page => { await page.evaluate(() => {
                  const label=document.createElement('div'); label.textContent='DIAGNOSTIC · NOT A VALIDATED RECONSTRUCTION';
                  label.style.cssText='position:fixed;bottom:12px;left:12px;right:12px;z-index:9999;color:white;background:#401d1ddd;padding:10px;font:600 13px sans-serif;text-align:center;pointer-events:none';
                  document.body.appendChild(label);
                }); return {diagnostic:true}; }"""])
            for first in range(0, count, 8):
                frames = []
                for index in range(first, min(first + 8, count)):
                    fraction = index / max(1, count - 1)
                    azimuth = orbit_start + fraction * (orbit_end - orbit_start) if view == "orbit" else 0
                    frames.append(dict(time=start if freeze_time else start + index / fps,
                                       az=azimuth, el=elevation if view == "orbit" else 0,
                                       path=str(work / "frames" / f"{index:06d}.png")))
                code = "async page => { const frames=" + json.dumps(frames) + "; for (const f of frames) {"
                code += "await page.evaluate(async f => await window.__recordStep(f.time," + str(1 / fps) + ",f.az,f.el," + str(zoom) + "), f);"
                code += "await page.screenshot({path:f.path,animations:'disabled'}); } return {captured:frames.length}; }"
                command(cli + ["run-code", code])
                print(f"Captured {min(first + 8, count)}/{count} frames", flush=True)
        finally:
            if opened:
                try:
                    command(cli + ["close"], timeout=15)
                except (RuntimeError, subprocess.TimeoutExpired):
                    pass
        if len(list((work / "frames").glob("*.png"))) != count:
            raise RuntimeError("capture did not produce the required number of frames")
        partial = work / "recording.mp4"
        level = "4.0" if math.ceil(width / 16) * math.ceil(height / 16) > 3600 else "3.1"
        command([programs["ffmpeg"], "-v", "error", "-framerate", str(fps), "-i",
                 str(work / "frames/%06d.png"), "-frames:v", str(count), "-an", "-c:v", "libx264",
                 "-threads", "2", "-preset", "veryfast", "-crf", "20", "-profile:v", "baseline",
                 "-level", level, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)])
        probe = subprocess.check_output([programs["ffprobe"], "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_read_frames,duration",
            "-of", "json", str(partial)], text=True)
        stream = json.loads(probe)["streams"][0]
        if stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p" or int(stream["nb_read_frames"]) != count or (stream["width"], stream["height"]) != (width, height):
            raise RuntimeError("encoded clip does not match the requested phone-compatible format")
        if abs(float(stream["duration"]) - count / fps) > 1 / fps:
            raise RuntimeError("encoded clip has an unexpected duration")
        metadata = dict(url=url, scene_quality=status, diagnostic=diagnostic,
            geometry_validated_by_capture=False, view=view, start_s=start, freeze_time=freeze_time,
            duration_s=count / fps, fps=fps, frames=count, width=width, height=height,
            codec="h264", pixel_format="yuv420p", hud=False,
            orbit=dict(start=orbit_start, end=orbit_end, elevation=elevation, zoom=zoom),
            method="frame-stepped native viewer canvas; local Playwright Chrome and ffmpeg")
        receipt.write_text(json.dumps(metadata, indent=2))
        receipt.chmod(0o600)
        # Same filesystem: link publishes atomically and refuses an output that
        # appeared while rendering, rather than overwriting another recording.
        os.link(partial, out)
        partial.unlink()
        out.chmod(0o600)
    return metadata


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--out", required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=6)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--view", choices=["chase", "orbit", "map"], default="orbit")
    parser.add_argument("--orbit-start", type=float, default=-25)
    parser.add_argument("--orbit-end", type=float, default=25)
    parser.add_argument("--elevation", type=float, default=10)
    parser.add_argument("--zoom", type=float, default=1)
    parser.add_argument("--freeze-time", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    args = vars(parser.parse_args())
    record(**args)
    print("Local H.264 MP4 verified. No files were uploaded.")


if __name__ == "__main__":
    main()
