"""Validate the reviewed registry selection stored with the tagged release source."""

from __future__ import annotations

import json
import os
from pathlib import Path

REGISTRIES = ("pypi", "npm", "crates-io")


def targets(path: Path) -> list[str]:
    """Returns an explicit valid registry selection or refuses ambiguous intent."""
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or set(value) != {"registries"}:
        raise ValueError("release targets must contain only registries")
    selected = value["registries"]
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(x, str) or x not in REGISTRIES for x in selected)
        or len(selected) != len(set(selected))
    ):
        raise ValueError("select one or more distinct known registries")
    return selected


if __name__ == "__main__":
    selected = targets(Path(__file__).resolve().parents[1] / ".github/release-targets.json")
    print("Reviewed release registries:", ", ".join(selected))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        for registry in REGISTRIES:
            print(f"{registry}={str(registry in selected).lower()}", file=out)
