"""Pytest configuration for optional --runslow execution."""

from __future__ import annotations

import os

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="Run slow full-model verification tests (takes ~12 minutes).",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    run_slow = bool(config.getoption("--runslow")) or os.environ.get("RUN_SLOW") == "1"
    if run_slow:
        return
    skip_slow = pytest.mark.skip(reason="slow test; pass --runslow or set RUN_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
