from epcheck.checks import (
    frozen,
    idle,
    jumps,
    lag,
    missing,
    stale,
    sync,
    timing,
    wrench,
)

CHECKS = {
    "missing": missing.run,
    "timing": timing.run,
    "sync": sync.run,
    "stale": stale.run,
    "frozen": frozen.run,
    "jumps": jumps.run,
    "lag": lag.run,
    "idle": idle.run,
    "wrench": wrench.run,
}
