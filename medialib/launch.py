"""How every command starts, from its console script to its own ``main``."""

from __future__ import annotations

import sys
from collections.abc import Callable

from medialib import commands
from medialib.lib import runlog, settings, tooldeps

__all__ = ["launch"]


def launch(main: Callable[..., int], module: str, argv: list | None = None,
           script_dir: bool = True) -> int:
    """Run ``main`` as the command ``module`` holds, and return its status.

    Pass ``__spec__.name`` for ``module`` (:func:`commands.program_name`).
    ``argv`` None is this process's own command line. ``script_dir`` False is
    for a ``main`` that keeps nothing beside the code and takes none.
    """
    settings.load()
    runlog.start_run(argv)
    program = commands.program_name(module)
    if tooldeps.require_declared_packages(program):
        return 1
    given: dict = {"program": program}
    if script_dir:
        given["script_dir"] = commands.script_dir()
    return main(sys.argv[1:] if argv is None else argv, **given)
