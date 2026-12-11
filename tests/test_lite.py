"""The install without the ``tui`` extra: nothing outside the TUI needs Textual or Rich.

Two guards keep it that way. Ruff's TID251 refuses an import of ``textual`` or
``rich`` anywhere outside ``src/sx/tui/``; the first test here catches what it
cannot see — an import that reaches them through another module. The rest check
what ``sx`` says when the browser it would open is not installed: how to get
it, never a traceback, and never for an import error that is a real fault.

CI also runs the whole suite where neither package is installed; there, the
TUI's own tests skip themselves.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import textwrap

import pytest

from sx import cli

#: How the hint says to get the TUI.
SPEC = '"sx[tui] @ git+https://github.com/junxit/agentic-session-explorer.git"'


def test_nothing_outside_the_tui_imports_textual_or_rich():
    """Every module but the TUI's imports with both packages missing."""
    script = textwrap.dedent(
        """
        import importlib, pkgutil, sys
        for name in ("textual", "rich"):
            sys.modules[name] = None  # importing it now fails, as if not installed
        import sx
        failed = []
        for module in pkgutil.walk_packages(sx.__path__, "sx."):
            if module.name == "sx.tui" or module.name.startswith("sx.tui."):
                continue
            try:
                importlib.import_module(module.name)
            except ImportError as exc:
                failed.append(f"{module.name}: {exc}")
        print("\\n".join(failed))
        sys.exit(1 if failed else 0)
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.fixture
def no_textual(monkeypatch):
    """Make importing Textual fail, as it does where the ``tui`` extra is not installed.

    The TUI's modules leave the import cache too, so importing them runs again
    and meets the missing package; the cache is restored afterwards.
    """
    monkeypatch.setitem(sys.modules, "textual", None)
    for name in [name for name in sys.modules if name in ("sx.tui.app", "sx.tui.screens")]:
        monkeypatch.delitem(sys.modules, name)


def test_bare_sx_without_textual_says_how_to_get_the_tui(no_textual, monkeypatch, capsys):
    """The default command explains itself instead of failing with a traceback."""
    monkeypatch.setattr("sx.cli.build_registry", lambda: ([], []))
    monkeypatch.setenv("SX_NO_UPDATE_CHECK", "1")

    assert cli.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith("The interactive browser is not installed: it needs Textual")
    assert f"run it:        uvx --from {SPEC} sx" in err
    assert f"install it:    uv tool install --force {SPEC}" in err
    assert "sx list, show, export, delete, orphans, move and memory" in err
    assert "Traceback" not in err


def test_sx_tui_without_textual_says_the_same(no_textual, capsys):
    """``sx tui`` is the same command as bare ``sx``."""
    assert cli.cmd_tui(argparse.Namespace()) == 1
    assert "from a clone:  uv run --extra tui sx" in capsys.readouterr().err


def test_a_broken_tui_is_not_passed_off_as_a_missing_extra(monkeypatch):
    """Only a missing Textual or Rich earns the hint; any other import error is a bug to see."""
    monkeypatch.setitem(sys.modules, "sx.tui.app", None)

    with pytest.raises(ImportError) as caught:
        cli.cmd_tui(argparse.Namespace())
    assert caught.value.name == "sx.tui.app"
