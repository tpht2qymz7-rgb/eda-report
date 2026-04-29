"""Configuration loader for the EDA report pipeline.

Supports YAML config files with CLI overrides.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "eda_report_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from a YAML file, falling back to defaults."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH

    defaults: dict[str, Any] = {
        "report": {
            "title": "EDA Report",
            "language": "en",
            "output_format": "both",
            "output_dir": "eda_output",
        },
        "data": {
            "sample_file": "sample_data/employee_survey.csv",
        },
        "analysis": {
            "correlation_method": "pearson",
            "normality_test": True,
            "hypothesis_tests": True,
        },
        "plots": {
            "dpi": 100,
            "style": "seaborn-v0_8",
            "figsize_width": 12,
            "figsize_height": 10,
        },
    }

    if config_path.exists():
        with open(config_path) as f:
            user_config = yaml.safe_load(f) or {}
        _deep_merge(defaults, user_config)

    # Environment variable overrides
    if os.environ.get("EDA_OUTPUT_DIR"):
        defaults["report"]["output_dir"] = os.environ["EDA_OUTPUT_DIR"]

    return defaults


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge *override* into *base* (in-place)."""
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
