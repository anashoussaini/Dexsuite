"""Tests that read ContactBench's own kit files are skipped where there is no contactbench-sim checkout.

The mechanism tests compare the built assets with the kit's geometry and settings, which the generator reads from a
contactbench-sim checkout (``scripts/assets/contactbench/kit.py``: ``../contactbench-sim`` beside this repository,
or the directory in ``CONTACTBENCH_ROOT``).  A test or a fixture that asks for the kit where there is none raises
``KitNotFound``; it is then reported as skipped, not as failed.  The tests of the tasks and of the experts use the
built assets only and run either way.
"""

from __future__ import annotations

import pytest

NEEDS_KIT = "reads ContactBench's kit: needs a contactbench-sim checkout beside the repository or in CONTACTBENCH_ROOT"


def _skip_without_kit(outcome) -> None:
    exc = outcome.excinfo[1] if outcome.excinfo else None
    # by name: importing the generator here would make every test of this directory import it
    if isinstance(exc, FileNotFoundError) and type(exc).__name__ == "KitNotFound":
        try:
            pytest.skip(NEEDS_KIT)                  # raised here, so that the report names this file
        except pytest.skip.Exception as skipped:
            outcome.force_exception(skipped)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    _skip_without_kit((yield))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _skip_without_kit((yield))
