#!/usr/bin/env python3
"""Open a private local scene in this Mac's browser, reusing only the right server.

The URL uses loopback and is usable only on the computer running the viewer.
No server is stopped if its port belongs to another process or scene directory.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, quote
from urllib.request import urlopen


CHECKOUT = Path(__file__).resolve().parents[1]


def matches_server(port, expected, timeout=1):
    """Match the exact built viewer and selected scene, not merely any scene list."""
    try:
        for resource, data in expected.items():
            with urlopen(f"http://127.0.0.1:{port}{resource}", timeout=timeout) as response:
                # A wrong server must not make the probe consume an unbounded body.
                body = response.read(len(data) + 1)
                if response.status != 200 or hashlib.sha256(body).digest() != hashlib.sha256(data).digest():
                    return False
        return True
    except HTTPError as error:
        error.close()
        return False
    except (OSError, URLError, TimeoutError):
        return False


def free_port(preferred=0):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", preferred))
        except OSError:
            if not preferred:
                raise
            sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def node_binary():
    candidates = [shutil.which("node"), "/opt/homebrew/opt/node@22/bin/node",
                  "/opt/homebrew/bin/node", "/usr/local/bin/node"]
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("Node.js is unavailable; install the viewer dependencies before launching")


def launch(scenes, scene, port=8090, at=0, mode="stitched", open_browser=True):
    scenes = Path(scenes).expanduser().resolve(strict=True)
    if not scene or scene in (".", "..") or any(c in scene for c in ("/", "\\", "\x00")):
        raise ValueError("scene must be one directory name")
    if not 1024 <= port <= 65535 or not math.isfinite(at) or at < 0:
        raise ValueError("invalid port or start time")
    root = (scenes / scene).resolve(strict=True)
    if root.parent != scenes:
        raise ValueError("scene must resolve directly within the selected scene directory")
    viewer = CHECKOUT / "viewer"
    index = viewer / "dist/index.html"
    if not index.is_file():
        raise RuntimeError("viewer is not built; run npm run build in viewer first")
    prefix = "/scenes/" + quote(scene, safe="") + "/"
    expected = {"/": index.read_bytes()}
    for name in ("map.json", "drive.json"):
        expected[prefix + name] = (root / name).read_bytes()
    manifest = json.loads(expected[prefix + "map.json"])
    if not manifest.get("tiles") and not manifest.get("surface"):
        raise ValueError("selected scene has no geometry")
    # Check the surface or one real tile as well as both manifests. This catches an incomplete
    # copy and an accidental server root that only exposes scene metadata.
    tile = manifest["surface"]["file"] if manifest.get("surface") else manifest["tiles"][0]["file"]
    tile_path = (root / tile).resolve(strict=True)
    if root not in tile_path.parents:
        raise ValueError("tile resolves outside the selected scene")
    expected[prefix + quote(tile, safe="/")] = tile_path.read_bytes()
    receipt = scenes / ".viewer-server.json"
    candidates = [port]
    try:
        previous = json.loads(receipt.read_text())
        if previous.get("scenes") == str(scenes) and 1024 <= previous["port"] <= 65535:
            candidates.append(previous["port"])
    except (OSError, ValueError, TypeError, KeyError):
        pass
    serving_port = next((p for p in dict.fromkeys(candidates) if matches_server(p, expected)), None)
    if serving_port is None:
        vite = viewer / "node_modules/vite/bin/vite.js"
        if not vite.is_file():
            raise RuntimeError("viewer dependencies are unavailable; run npm install in viewer first")
        serving_port = free_port(port)
        log_path = scenes / ".viewer-server.log"
        log = log_path.open("ab")
        log_path.chmod(0o600)
        # Different private scene roots can legitimately need separate previews
        # of this build. Bypass only Vite's project-wide duplicate-process check;
        # the new process still binds loopback and must own its exact free port.
        process = subprocess.Popen(
            [node_binary(), str(vite), "preview", "--host", "127.0.0.1",
             "--port", str(serving_port), "--strictPort", "--bypass-lock"], cwd=viewer,
            env=dict(os.environ, RS_SCENES=str(scenes)), stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
        )
        log.close()
        ready = False
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            if matches_server(serving_port, expected):
                ready = True
                break
            time.sleep(0.2)
        if not ready:
            if process.poll() is None:
                process.terminate()  # only the child started by this invocation
                process.wait(timeout=5)
            raise RuntimeError(f"viewer did not serve the selected scene; inspect {log_path}")
        receipt.write_text(json.dumps(dict(port=serving_port, pid=process.pid, scenes=str(scenes))))
        receipt.chmod(0o600)
    query = urlencode(dict(scene=scene, mode=mode, paused=1, t=at))
    url = f"http://127.0.0.1:{serving_port}/?{query}"
    if open_browser:
        if sys.platform != "darwin":
            raise RuntimeError("open this URL in a browser on the viewer computer: " + url)
        subprocess.run(["open", url], check=True)
    return url


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", required=True, type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--time", type=float, default=0)
    parser.add_argument("--mode", choices=["live", "stitched", "memory"], default="stitched")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    print(launch(args.scenes, args.scene, args.port, args.time, args.mode, not args.no_open))
    print("Local only: this URL must be opened in a browser on this computer.")


if __name__ == "__main__":
    main()
