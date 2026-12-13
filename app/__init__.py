"""Make the customer's literal command work from the delivery root.

The ticket specifies ``python -m app.modules.sai.eval run --task visit_minutes``. Our
delivery ships the package at ``solution/app/...`` (the assembly convention), so the
literal command failed with ``ModuleNotFoundError: No module named 'app'`` unless the
buyer set ``PYTHONPATH=solution``. The README documented the workaround, but a reviewer
runs the command from the brief verbatim — so this thin root package extends its package
path into ``solution/app`` and the literal command works.

Nothing is copied and nothing is shadowed: ``app.modules.sai.eval`` resolves to the real
files under ``solution/app``.
"""
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_SOLUTION_APP = _HERE.parent / "solution" / "app"

if _SOLUTION_APP.is_dir():
    # `__path__` decides where submodules are looked up; put the real code first.
    __path__ = [str(_SOLUTION_APP)] + [p for p in __path__ if p != str(_SOLUTION_APP)]
    if str(_SOLUTION_APP.parent) not in sys.path:
        sys.path.insert(0, str(_SOLUTION_APP.parent))
