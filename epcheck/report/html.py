from __future__ import annotations

import html
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("template.html")


def _slim(scan: dict) -> dict:
    out = {k: v for k, v in scan.items() if k != "thresholds"}
    out["episodes"] = []
    for e in scan["episodes"]:
        e = dict(e)
        e["findings"] = [f for f in e["findings"] if f["severity"] != "info" or f["check"] == "idle"] + [
            f for f in e["findings"] if f["severity"] == "info" and f["check"] != "idle" and f["kind"] != "constant_channel"
        ][:40]
        out["episodes"].append(e)
    return out


def render(scan: dict, title: str | None = None) -> str:
    title = title or f"epcheck: {scan['dataset']['name']}"
    data = json.dumps(_slim(scan), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page = TEMPLATE.read_text()
    return page.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)
