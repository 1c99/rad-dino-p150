#!/usr/bin/env python3
"""Build (and optionally send) a `POST /predict` request for rad-dino-p150. Standard library only, Python 3.9+.

    python3 code/tt_rad_dino/server/client.py --image code/tt_rad_dino/samples/cxr_normal.jpeg --out req.json
    curl -s localhost:20000/predict -H 'Content-Type: application/json' -d @req.json

    python3 code/tt_rad_dino/server/client.py --image chest_xray.png --url http://127.0.0.1:20000 [--patch-tokens]
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def build_request(image: str, return_patch_tokens: bool = False, probe: bool = True) -> Dict[str, Any]:
    return {"image": base64.b64encode(Path(image).read_bytes()).decode(), "return_patch_tokens": return_patch_tokens,
            "probe": probe}


def call(base: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: float = 7200.0) -> Tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode(errors="replace")


def wait_ready(base: str, wait_s: float) -> Dict[str, Any]:
    deadline, last = time.monotonic() + wait_s, {"status": "unreachable"}
    while True:
        try:
            _, last = call(base, "/health", timeout=10)
            if isinstance(last, dict) and last.get("status") in ("ok", "error"):
                return last
        except OSError as e:
            last = {"status": "unreachable", "error": str(e)}
        if time.monotonic() >= deadline:
            return last
        time.sleep(2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--image", required=True, help="JPEG / PNG chest X-ray")
    ap.add_argument("--patch-tokens", action="store_true", help="also return the 37 x 37 x 768 patch tokens")
    ap.add_argument("--no-probe", action="store_true", help="skip the pneumonia probe")
    ap.add_argument("--out", type=Path, help="also write the request JSON to this file (without --url, nothing is sent)")
    ap.add_argument("--url", help="send the request to this server and print the response")
    a = ap.parse_args(argv)
    body = build_request(a.image, a.patch_tokens, not a.no_probe)
    if a.out:
        a.out.write_text(json.dumps(body))
    if a.url:
        code, resp = call(a.url, "/predict", body)
        print(json.dumps(resp, indent=1) if isinstance(resp, dict) else resp)
        return 0 if code == 200 else 1
    if not a.out:
        json.dump(body, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
