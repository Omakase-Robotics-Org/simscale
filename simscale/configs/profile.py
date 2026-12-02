"""Read portable task overrides for replay, annotation and generation."""

import json
from pathlib import Path


def load_task_profile(path: Path | None) -> dict:
    """Load optional asset paths and resolved-config overrides from a JSON object."""
    if path is None:
        return {}
    profile = json.loads(path.read_text(encoding="utf-8"))
    fields = {"assets_instance_paths", "config_overrides"}
    if not isinstance(profile, dict) or profile.keys() - fields:
        raise ValueError(f"{path}: expected an object with optional fields {sorted(fields)}")
    for key, value in profile.items():
        if not isinstance(value, dict):
            raise ValueError(f"{path}: {key} must be an object")
    return profile
