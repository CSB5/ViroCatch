"""Shared command-line error handling for the playback analysis scripts."""

from __future__ import annotations

import sys
from collections.abc import Callable


EXPECTED_USER_ERRORS = (OSError, RuntimeError, ValueError)


def run_cli(main: Callable[[], None]) -> int:
    """Run a command and present expected input/configuration errors concisely."""
    try:
        main()
    except EXPECTED_USER_ERRORS as exc:
        if isinstance(exc, FileNotFoundError) and exc.filename:
            message = f"File does not exist: {exc.filename}"
        else:
            message = str(exc)
        print(f"Error: {message}", file=sys.stderr)
        return 1
    return 0
