from __future__ import annotations

from typing import Any

from doppl.questions.types import AnyQuestion

_KNOWN_KEYS = {"binary_codes", "continuous", "min", "max", "reverse", "scale_max"}


def apply_coding_rule(q: AnyQuestion, parsed_value: Any) -> Any:
    rule = q.coding_rule
    if rule is None:
        return parsed_value

    for k in rule:
        if k not in _KNOWN_KEYS:
            raise ValueError(f"Unknown coding_rule key: {k}")

    if "binary_codes" in rule:
        return 1 if parsed_value in rule["binary_codes"] else 0

    if rule.get("continuous"):
        v = float(parsed_value)
        lo = rule.get("min")
        hi = rule.get("max")
        if lo is not None and v < lo:
            v = float(lo)
        if hi is not None and v > hi:
            v = float(hi)
        return v

    if rule.get("reverse"):
        scale_max = rule["scale_max"]
        return scale_max - float(parsed_value)

    return parsed_value
