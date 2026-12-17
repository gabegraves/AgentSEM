"""Practice task names and measurement units."""

TASKS = tuple(
    "try-hunt-" + suffix
    for suffix in (
        "particle-find",
        "particle-size",
        "pad-crack",
        "gap-particle",
        "track-crack",
        "track-short",
        "patch-etched",
        "patch-unetched",
        "cone-angle",
    )
)
MEASURE = {TASKS[1]: "m", TASKS[7]: "m", TASKS[8]: "rad"}
