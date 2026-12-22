from __future__ import annotations

ORDER = {"info": 0, "warn": 1, "critical": 2}


def severity(check: str, kind: str, value, thresholds: dict) -> str:
    rule = thresholds.get(check, {}).get("severity", {}).get(kind)
    if not rule or value is None:
        return "info"
    if "critical" in rule and value >= rule["critical"]:
        return "critical"
    if "warn" in rule and value >= rule["warn"]:
        return "warn"
    return "info"


def assign(findings: list[dict], thresholds: dict) -> list[dict]:
    for f in findings:
        f["severity"] = severity(f["check"], f["kind"], f["value"], thresholds)
    return findings


def verdict(findings: list[dict]) -> str:
    worst = max((ORDER[f["severity"]] for f in findings), default=0)
    if worst == 2:
        return "problem"
    if worst == 1:
        return "check"
    if any(f["check"] == "idle" for f in findings):
        return "trim"
    return "clean"
